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
_ATTEMPT_COLUMNS = (
    ("Дата (UTC)", "created_at"),
    ("Движок", "engine"),
    ("Протокол", "protocol"),
    ("Маршрут", "route"),
    ("Сценарий", "scenario"),
    ("Единица", "unit"),
    ("Попыток", "attempts"),
    ("Целей с прогнозом", "valid_trials"),
    ("Всего целей", "expected_trials"),
    ("Успешно целей (с потерями)", "target_success"),
    ("Успешно целей (%)", "target_success_rate"),
    ("Успешно попыток (%)", "hit_rate"),
    ("Потери попыток (%)", "loss_rate"),
    ("Радиус (px)", "radius_px"),
    ("Экран (px)", "screen"),
    ("Средняя (px)", "mean_px"),
    ("Медиана (px)", "median_px"),
    ("P90 (px)", "p90_px"),
    ("P95 (px)", "p95_px"),
    ("RMSE (px)", "rmse_px"),
    ("Средняя (см)", "mean_cm"),
    ("Средняя (°)", "mean_deg"),
    ("Время выполнения (с)", "wall_s"),
    ("Поза головы", "pose_verified"),
    ("Накладные расходы привязки (с)", "anchor_overhead_s"),
    ("Доля привязки (%)", "anchor_overhead_pct"),
    ("Калибровка (с)", "calibration_s"),
)
_MIXED_COLUMNS = _COLUMNS + (
    ("Единица", "unit"),
    ("Попыток", "attempts"),
    ("Успешно целей (с потерями)", "target_success"),
    ("Успешно целей (%)", "target_success_rate"),
    ("Радиус (px)", "radius_px"),
    ("Время выполнения (с)", "wall_s"),
    ("Поза головы", "pose_verified"),
    ("Накладные расходы привязки (с)", "anchor_overhead_s"),
    ("Доля привязки (%)", "anchor_overhead_pct"),
)
_PERCENTAGES = {"hit_rate", "loss_rate", "selection_accuracy", "target_success_rate"}
_ATTEMPT_HIDDEN = {
    "captured",
    "processed",
    "skipped",
    "skip_rate",
    "capture_fps",
    "prediction_fps",
    "processing_fps",
    "camera_fps",
    "mean_latency_ms",
    "median_latency_ms",
    "p90_latency_ms",
    "p95_latency_ms",
    "rmse_latency_ms",
    "mean_cpu",
    "median_cpu",
    "p90_cpu",
    "p95_cpu",
    "rmse_cpu",
    "mean_ram",
    "median_ram",
    "p90_ram",
    "p95_ram",
    "rmse_ram",
    "mean_gpu_mib",
    "median_gpu_mib",
    "p90_gpu_mib",
    "p95_gpu_mib",
    "rmse_gpu_mib",
    "jitter_px",
    "duration_s",
    "latency_ms",
    "cpu",
    "ram",
    "fps",
    "gpu_mib",
}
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


def _is_attempt(report):
    return str(report.get("meta", {}).get("unit", "")).lower() == "attempt"


def _valid_point(value):
    try:
        return (
            isinstance(value, (list, tuple, np.ndarray))
            and len(value) == 2
            and all(_numeric(item) for item in value)
        )
    except TypeError:
        return False


def _attempt_metrics(meta, rows):
    groups = {}
    order = []
    for row in rows:
        trial = row.get("trial")
        if not _numeric(trial) or isinstance(trial, bool):
            target = row.get("target")
            trial = ("target", tuple(target)) if _valid_point(target) else ("row", len(order))
        if trial not in groups:
            groups[trial] = []
            order.append(trial)
        groups[trial].append(row)
    expected = meta.get("expected_trials")
    keys = []
    if isinstance(expected, int) and not isinstance(expected, bool) and expected > 0:
        keys.extend(range(expected))
    keys.extend(key for key in order if key not in keys)
    targets = []
    success = 0
    for position, key in enumerate(keys, 1):
        items = groups.get(key, [])
        hits = sum(
            1 for row in items if _valid_point(row.get("pred")) and bool(row.get("hit"))
        )
        predicted = sum(1 for row in items if _valid_point(row.get("pred")))
        lost = len(items) - predicted
        ok = hits > 0
        if ok:
            success += 1
            status = "успех"
        elif not items:
            status = "нет попытки (потеря)"
        elif predicted == 0:
            status = "потеря"
        elif lost:
            status = "промах и потеря"
        else:
            status = "промах"
        index = key + 1 if isinstance(key, int) and not isinstance(key, bool) else position
        targets.append(
            {
                "index": index,
                "attempts": len(items),
                "hits": hits,
                "predicted": predicted,
                "lost": lost,
                "success": ok,
                "status": status,
            }
        )
    hits = sum(
        1 for row in rows if _valid_point(row.get("pred")) and bool(row.get("hit"))
    )
    predicted = sum(1 for row in rows if _valid_point(row.get("pred")))
    return {
        "attempts": len(rows),
        "hits": hits,
        "predicted": predicted,
        "lost": len(rows) - predicted,
        "success": success,
        "total": len(keys),
        "target_success_rate": success / len(keys) if keys else None,
        "targets": targets,
    }


def _anchor_metrics(meta):
    if "anchor_s" not in meta:
        return None
    raw = meta.get("anchor_s")
    source = raw if isinstance(raw, (list, tuple)) else [raw]
    values = [item for item in source if _numeric(item)]
    total = sum(values)
    wall = meta.get("wall_s")
    share = (
        100 * total / wall
        if _numeric(wall) and wall > 0 and total is not None
        else None
    )
    return {
        "total": total,
        "mean": total / len(values) if values else None,
        "count": len(values),
        "share": share,
    }


def _pose_text(meta):
    if "pose_verified" in meta:
        return "подтверждена" if meta.get("pose_verified") is True else "не подтверждена"
    if meta.get("unconfirmed_turns"):
        return "не подтверждена"
    return None


def _shared_pipeline(report):
    meta = report.get("meta", {})
    timing = meta.get("timing")
    return timing == "shared_pipeline" or bool(_is_attempt(report) and meta.get("paired_run"))


def _protocol_text(report):
    meta = report.get("meta", {})
    protocol = meta.get("protocol", report.get("protocol"))
    text = _display(protocol) if protocol is not None else "—"
    timing = meta.get("timing")
    marker = ""
    if timing == "shared_pipeline" or _shared_pipeline(report):
        marker = "совместный замер, общий конвейер"
    elif timing:
        marker = str(timing)
    if marker:
        lowered = text.lower()
        if "совместн" in marker and "совместн" in lowered:
            if "общий конвейер" not in lowered:
                text += " • общий конвейер"
        elif marker.lower() not in lowered:
            text += f" • {marker}"
    return text


def _paired_text(report):
    meta = report.get("meta", {})
    timing = meta.get("timing")
    paired = meta.get("paired_run")
    if not timing and not paired:
        return None
    parts = []
    if timing == "shared_pipeline" or _shared_pipeline(report):
        parts.append("совместный замер, общий конвейер (shared_pipeline)")
    elif timing:
        parts.append(str(timing))
    if paired:
        parts.append(f"идентификатор пары (paired_run): {paired}")
    return "Парный протокол: " + "; ".join(parts)


def _anchor_text(meta):
    metrics = _anchor_metrics(meta)
    if metrics is None:
        return None
    parts = [f"{metrics['total']:.2f} с"]
    if metrics["count"]:
        parts.append(f"среднее {metrics['mean']:.2f} с, n={metrics['count']}")
    else:
        parts.append("нет измерений")
    if metrics["share"] is not None:
        parts.append(f"{metrics['share']:.1f} % времени выполнения")
    return "Накладные расходы привязки к центру: " + "; ".join(parts)


def _column_value(report, key):
    meta = report.get("meta", {})
    summary = report.get("summary", {})
    attempt = _is_attempt(report)
    if key == "unit":
        return "попытки" if attempt else "кадры"
    if key == "protocol":
        return _protocol_text(report)
    if key == "pose_verified":
        return _pose_text(meta)
    if key in ("anchor_overhead_s", "anchor_overhead_pct"):
        metrics = _anchor_metrics(meta)
        if metrics is None:
            return None
        return metrics["total"] if key.endswith("_s") else metrics["share"]
    if attempt:
        metrics = None
        if key in (
            "attempts",
            "target_success",
            "target_success_rate",
            "expected_trials",
        ):
            metrics = _attempt_metrics(meta, report.get("rows", []))
        if key == "attempts":
            return metrics["attempts"]
        if key == "target_success":
            return metrics["success"]
        if key == "target_success_rate":
            rate = metrics["target_success_rate"]
            return None if rate is None else rate * 100
        if key == "expected_trials":
            return metrics["total"]
        if key in _ATTEMPT_HIDDEN:
            return None
    elif key in ("attempts", "target_success", "target_success_rate", "radius_px"):
        return None
    value = report.get(key, summary.get(key, meta.get(key)))
    if value is not None and key in _PERCENTAGES:
        return value * 100
    return value


def _columns_for(reports):
    attempts = [report for report in reports if _is_attempt(report)]
    frames = [report for report in reports if not _is_attempt(report)]
    if attempts and not frames:
        return _ATTEMPT_COLUMNS
    if frames and not attempts:
        columns = list(_COLUMNS)
        if any("jump_threshold_px" in report.get("meta", {}) for report in frames):
            columns.extend([("Скачок P95 (px)", "p95_jump_px"), ("Скачок максимум (px)", "max_jump_px")])
        if any("wall_s" in report.get("meta", {}) for report in frames):
            columns.append(("Время выполнения (с)", "wall_s"))
        if any("pose_verified" in report.get("meta", {}) for report in frames):
            columns.append(("Поза головы", "pose_verified"))
        if any("anchor_s" in report.get("meta", {}) for report in frames):
            columns.append(("Накладные расходы привязки (с)", "anchor_overhead_s"))
            columns.append(("Доля привязки (%)", "anchor_overhead_pct"))
        return tuple(columns)
    if attempts:
        return _MIXED_COLUMNS
    return _COLUMNS


def _csv_value(value):
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


class _Plot(QWidget):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.unit = "frames"
        self.points = []
        self.screen = None
        self.setMinimumSize(320, 220)

    def load(self, report):
        self.points = []
        self.screen = None
        self.unit = "frames"
        if report is not None:
            self.unit = "attempt" if _is_attempt(report) else "frames"
            self.screen = report["meta"].get("screen")
            for row in report["rows"]:
                if self.mode == "latency":
                    if self.unit == "attempt":
                        continue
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
        attempt = self.unit == "attempt"
        if self.mode == "map" and self.points:
            self._draw_map(painter, plot)
        elif self.mode != "map" and any(y is not None for _, y in self.points):
            self._draw_series(painter, plot)
        elif attempt and self.mode == "latency":
            painter.drawText(
                plot, Qt.AlignmentFlag.AlignCenter, "Задержка не измеряется для попыток"
            )
        elif attempt and self.mode == "error":
            painter.drawText(
                plot, Qt.AlignmentFlag.AlignCenter, "Нет оценённых попыток (потери)"
            )
        elif attempt:
            painter.drawText(plot, Qt.AlignmentFlag.AlignCenter, "Нет данных попыток")
        else:
            painter.drawText(plot, Qt.AlignmentFlag.AlignCenter, "Нет данных")

    def _draw_series(self, painter, plot):
        attempt = self.unit == "attempt"
        left, right = self.points[0][0], self.points[-1][0]
        if right == left:
            left -= 0.5
            right += 0.5
        maximum = max(y for _, y in self.points if y is not None) or 1
        if self.mode == "error":
            label = "Ошибка попытки, px" if attempt else "Ошибка, px"
        else:
            label = "Задержка, мс"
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
        painter.drawText(
            QPointF(plot.left(), plot.bottom() + 35),
            "Время попытки, с" if attempt else "Время, с",
        )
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
        if self.unit == "attempt":
            painter.drawText(QPointF(plot.left(), plot.top() - 9), "Карта ошибок попыток, px")
            legend = "Попытки; серый: потеря или нет ошибки"
            if maximum is not None:
                legend = f"Попытки; синий → красный: 0–{maximum:.3g} px; серый: потеря/нет данных"
        else:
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
        self.tabs = QTabWidget()
        self.plots = [_Plot(mode) for mode in ("error", "latency", "map")]
        for plot, label in zip(self.plots, ("Ошибка во времени", "Задержка", "Карта ошибок")):
            self.tabs.addTab(plot, label)
        self.tabs.addTab(self.details, "Сводка и зоны")

        layout = QVBoxLayout(self)
        layout.addLayout(buttons)
        layout.addWidget(self.table, 1)
        layout.addWidget(self.tabs, 2)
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
            trial = [r for r in report["rows"] if r.get("trial") == i]
            stats = summarize({"screen": meta.get("screen")}, trial)
            item = {k: stats[k] for k in ("valid", "median_px", "p95_px", "hit_rate", "jitter_px")}
            if _is_attempt(report):
                metrics = _attempt_metrics(meta, report["rows"])
                target = next(
                    (entry for entry in metrics["targets"] if entry["index"] == i + 1), None
                )
                if target is not None:
                    item.update(
                        attempts=target["attempts"],
                        hits=target["hits"],
                        lost=target["lost"],
                        success=target["success"],
                    )
            report["trials"].append(item)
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
        columns = _columns_for(self.reports)
        self.columns = columns
        self.table.blockSignals(True)
        self.table.setColumnCount(len(columns))
        self.table.setHorizontalHeaderLabels([label for label, _ in columns])
        self.table.setRowCount(len(self.reports))
        for row, report in enumerate(self.reports):
            for col, (_, key) in enumerate(columns):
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
        attempt = report is not None and _is_attempt(report)
        self.json_button.setEnabled(report is not None)
        self.frames_button.setEnabled(report is not None)
        self.frames_button.setText("CSV попыток…" if attempt else "CSV кадров…")
        self.comparison_button.setEnabled(bool(self.reports))
        self.tabs.setTabText(0, "Ошибка попытки" if attempt else "Ошибка во времени")
        self.tabs.setTabText(1, "Задержка недоступна" if attempt else "Задержка")
        self.tabs.setTabText(2, "Карта попыток" if attempt else "Карта ошибок")
        for plot in self.plots:
            plot.load(report)
        if report is None:
            self.details.setPlainText("В истории пока нет прогонов.")
            return
        if attempt:
            self._show_attempt_details(report)
        else:
            self._show_frame_details(report)

    @staticmethod
    def _common_details(report):
        meta = report.get("meta", {})
        details = []
        paired = _paired_text(report)
        if paired:
            details.append(paired)
        pose = _pose_text(meta)
        if pose:
            details.append(f"Поза головы: {pose}")
        turns = meta.get("unconfirmed_turns")
        if isinstance(turns, list) and turns:
            details.append("Не подтверждённые повороты: " + ", ".join(map(str, turns)))
        wall = meta.get("wall_s")
        if _numeric(wall):
            details.append(f"Время выполнения (с): {wall:.2f}")
        anchor = _anchor_text(meta)
        if anchor:
            details.append(anchor)
        return details

    def _show_attempt_details(self, report):
        meta = report.get("meta", {})
        summary = report["summary"]
        metrics = _attempt_metrics(meta, report["rows"])
        details = [
            f"Дата (UTC): {_display(_column_value(report, 'created_at'))}",
            f"Движок: {_display(_column_value(report, 'engine'))}",
            f"Протокол: {_display(_protocol_text(report))}",
            f"Маршрут: {_display(_column_value(report, 'route'))}",
            f"Сценарий: {_display(_column_value(report, 'scenario'))}",
            "Единица учёта: попытка (unit='attempt', не кадр)",
        ]
        details.extend(self._common_details(report))
        if meta.get("endpoint_note"):
            details.append(meta["endpoint_note"])
            times = [r["elapsed_s"] for r in report["rows"]
                     if r.get("hit") and _numeric(r.get("elapsed_s"))]
            if times:
                details.append(f"Медиана времени до удержания: {np.median(times):.2f} с")
        radius = meta.get("radius_px")
        if _numeric(radius):
            details.append(f"Радиус попадания: {_display(radius)} px")
        details.extend(
            (
                "",
                f"Попыток: {metrics['attempts']}; с прогнозом: {metrics['predicted']}; "
                f"потеряно без прогноза: {metrics['lost']}",
                f"Успешно попыток (потери учитываются): {metrics['hits']} / {metrics['attempts']}"
                + (
                    f" ({_display(100 * metrics['hits'] / metrics['attempts'])} %)"
                    if metrics["attempts"]
                    else ""
                ),
                f"Успешно целей (с потерями): {metrics['success']} / {metrics['total']}"
                + (
                    f" ({_display(100 * metrics['target_success_rate'])} %)"
                    if metrics["target_success_rate"] is not None
                    else ""
                ),
                f"Ошибка по попыткам с прогнозом: средняя {_display(summary.get('mean_px'))} px, "
                f"медиана {_display(summary.get('median_px'))} px, "
                f"P95 {_display(summary.get('p95_px'))} px, RMSE {_display(summary.get('rmse_px'))} px",
                "Потери не дают ошибки, но входят в знаменатель успеха целей и попыток.",
                "",
                "Цели (потери считаются неудачей):",
            )
        )
        for target in metrics["targets"]:
            details.append(
                f"Цель {target['index']}: {target['status']}, "
                f"успехов {target['hits']} / {target['attempts']}, потерь {target['lost']}"
            )
        self.details.setPlainText("\n".join(details))

    def _show_frame_details(self, report):
        summary = report["summary"]
        details = [f"{label}: {_display(_column_value(report, key))}" for label, key in _COLUMNS]
        meta = report["meta"]
        if summary.get("jump_pairs"):
            details.append(f"Скачок P95 / макс.: {summary['p95_jump_px']:.0f} / "
                           f"{summary['max_jump_px']:.0f} px ({summary['jump_pairs']} пар)")
        if "stimulus" in meta:
            style = {0:"Точка", 1:"Прыгающий шарик", 2:"Шарик и блоки"}.get(meta["stimulus"],"—")
            details.append("Оформление калибровки: "+style)
        if report["rows"] and "seat" in report["rows"][0]:
            from .seating import report as seat_report
            details.append(seat_report(report["rows"],meta["screen"]))
        details.extend(self._common_details(report))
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
        attempt = _is_attempt(report)
        if attempt:
            columns = ["trial", "target", "pred", "hit", "t"]
        else:
            columns = ["t", "trial", "target", "pred", "hit", "latency_ms", "cpu", "ram", "fps", "pose"]
        extras = sorted({key for row in report["rows"] for key in row} - set(columns))
        if attempt:
            extras = [key for key in extras if key not in _ATTEMPT_HIDDEN]
        columns.extend(extras)
        name = "computed_error_px"
        while name in columns:
            name += "_"
        self._export_csv(
            "Экспорт попыток" if attempt else "Экспорт кадров",
            "gaze-attempts.csv" if attempt else "gaze-frames.csv",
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
        columns = _columns_for(self.reports)
        self._export_csv(
            "Экспорт сравнения",
            "gaze-comparison.csv",
            [label for label, _ in columns],
            (
                [_csv_value(_column_value(report, key)) for _, key in columns]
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
