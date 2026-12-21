import csv
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel, QListWidget,
    QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

DATA_DIR = Path("gaze_lab_data")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                         encoding="utf-8")
    temporary.replace(path)


class GazePlot(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(190)
        self.target, self.points, self.keys, self.heat = None, [], {}, {}

    def set_data(self, target=None, points=(), keys=None, heat=None):
        self.target = target
        self.points = list(points)
        self.keys = keys or {}
        self.heat = heat or {}
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        area = QRectF(self.rect()).adjusted(12, 12, -12, -12)
        painter.fillRect(area, QColor("#172031"))
        if not (self.points or self.keys or self.target is not None):
            painter.setPen(QColor("#c1cadd"))
            painter.drawText(area, Qt.AlignmentFlag.AlignCenter, "Нет данных для визуализации")
            return

        def point(xy):
            return QPointF(area.left() + xy[0] * area.width(),
                           area.top() + xy[1] * area.height())

        for key, (x, y, w, h) in self.keys.items():
            box = QRectF(point((x, y)), point((x + w, y + h)))
            color = QColor("#243348")
            if key in self.heat:
                value = self.heat[key]
                color = QColor.fromHsv(round(120 * max(0, min(1, value))), 160, 133)
            painter.fillRect(box, color)
            painter.setPen(QColor("#c1cadd"))
            painter.drawRect(box)
            if box.width() >= 24 and box.height() >= 14:
                painter.drawText(box, Qt.AlignmentFlag.AlignCenter, str(key))

        painter.setClipRect(area)
        painter.setPen(QPen(QColor("#8cb6ff"), 2))
        points = [point(xy) for xy in self.points]
        for first, second in zip(points, points[1:]):
            painter.drawLine(first, second)
        if points:
            painter.setBrush(QColor("#8cb6ff"))
            painter.drawEllipse(points[-1], 4, 4)
        if self.target is not None:
            painter.setPen(QPen(QColor("#ffc276"), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(point(self.target), 7, 7)


class AccuracyPlot(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(120)
        self.rows = []

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QColor("#dbe6f5"))
        if not self.rows:
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Нет данных о попаданиях")
            return
        stride = max(15, min(26, self.height() // len(self.rows)))
        for index, (label, hit) in enumerate(self.rows):
            y = index * stride
            painter.drawText(QRectF(0, y, 170, stride), Qt.AlignmentFlag.AlignVCenter, label)
            if hit is None:
                painter.drawText(QRectF(176, y, 140, stride), Qt.AlignmentFlag.AlignVCenter, "Нет данных")
                continue
            width = max(0, self.width() - 245)
            bar = QRectF(176, y + 3, width, stride - 6)
            painter.fillRect(bar, QColor("#263348"))
            bar.setWidth(width * max(0, min(1, hit / 100)))
            painter.fillRect(bar, QColor("#568cec"))
            painter.drawText(QRectF(181 + width, y, 64, stride), Qt.AlignmentFlag.AlignVCenter,
                             f"{hit:.1f}%")


def add_button(layout, title, action):
    button = QPushButton(title)
    button.clicked.connect(action)
    layout.addWidget(button)
    return button


def page(title):
    widget = QWidget()
    layout = QVBoxLayout(widget)
    heading = QLabel(title)
    heading.setObjectName("pageTitle")
    layout.addWidget(heading)
    return widget, layout


def fill_table(table, columns, rows):
    table.clear()
    table.setColumnCount(len(columns))
    table.setHorizontalHeaderLabels(columns)
    table.setRowCount(len(rows))
    for row_index, row in enumerate(rows):
        for column_index, value in enumerate(row):
            if isinstance(value, float):
                value = f"{value:.2f}"
            table.setItem(row_index, column_index,
                          QTableWidgetItem("Нет данных" if value is None else str(value)))
    table.resizeColumnsToContents()

METRICS = (
    ("hit_pct", "Целевая клавиша, %"), ("wrong_pct", "Другая клавиша, %"),
    ("gap_pct", "Промежуток, %"), ("mean_px", "Средняя, px"),
    ("median_px", "Медиана, px"), ("p95_px", "P95, px"), ("max_px", "Макс., px"),
    ("jitter_px", "Разброс, px"), ("predict_us", "Прогноз, мкс"), ("fixations", "Фиксации"),
)
KINDS = {"real": "Реальные данные", "synthetic": "Синтетические данные",
         "unknown": "Происхождение данных неизвестно", "live": "Живой ввод"}


class OfflineMixin:
    dataset = None
    comparison = None

    def build_comparison(self):
        from .algorithms import ALGORITHMS

        widget, layout = page("Сравнение")
        self.dataset_info = QLabel("Нет датасета. Запиши фиксации или открой JSON.")
        self.dataset_info.setWordWrap(True)
        layout.addWidget(self.dataset_info)
        actions = QHBoxLayout()
        add_button(actions, "Открыть датасет", self.import_dataset)
        add_button(actions, "Запустить сравнение", self.run_comparison)
        self.comparison_save = add_button(actions, "Сохранить эксперимент", self.save_comparison)
        self.comparison_save.setEnabled(False)
        layout.addLayout(actions)
        self.method_checks = {}
        for ids in (list(ALGORITHMS)[:3], list(ALGORITHMS)[3:]):
            row = QHBoxLayout()
            for method in ids:
                check = QCheckBox(ALGORITHMS[method])
                check.setChecked(True)
                self.method_checks[method] = check
                row.addWidget(check)
            row.addStretch()
            layout.addLayout(row)
        self.result_info = QLabel("Нет результатов")
        self.result_info.setWordWrap(True)
        layout.addWidget(self.result_info)
        self.result_table = QTableWidget()
        self.result_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.result_table, 1)
        self.accuracy = AccuracyPlot()
        layout.addWidget(self.accuracy)
        if self.dataset is not None:
            self.accept_dataset(self.dataset)
        return widget

    def accept_dataset(self, dataset):
        self.dataset = dataset
        if hasattr(self, "dataset_info"):
            roles = [fixation["role"] for fixation in dataset["fixations"]]
            self.dataset_info.setText(
                f"{KINDS.get(dataset['kind'], dataset['kind'])} · {dataset['id']} · "
                f"обучение {roles.count('fit')} · проверка {roles.count('val')} · тест {roles.count('test')}"
            )

    def import_dataset(self):
        from .benchmark import load_dataset

        path, _ = QFileDialog.getOpenFileName(self, "Открыть датасет", "", "JSON (*.json)")
        if path:
            try:
                self.accept_dataset(load_dataset(path))
            except (OSError, ValueError, KeyError, TypeError) as error:
                QMessageBox.warning(self, "Ошибка импорта", str(error))

    def run_comparison(self):
        from .benchmark import compare

        methods = [method for method, check in self.method_checks.items() if check.isChecked()]
        if self.dataset is None or not methods:
            QMessageBox.information(self, "Сравнение", "Открой датасет и выбери алгоритмы.")
            return
        try:
            settings = getattr(self, "benchmark_params", lambda: {})()
            self.show_comparison(compare(self.dataset, methods, **settings))
        except (ValueError, KeyError, TypeError) as error:
            QMessageBox.warning(self, "Сравнение недоступно", str(error))

    def show_comparison(self, result):
        from .algorithms import ALGORITHMS

        self.comparison = result
        kind = KINDS.get(result.get("kind"), "Происхождение данных неизвестно")
        self.result_info.setText(f"Результат · {kind} · {result.get('dataset_id', 'Нет данных')}")
        rows, chart = [], []
        for method in result.get("results", []):
            algorithm = ALGORITHMS.get(method["algorithm"], method["algorithm"])
            metrics = method.get("metrics", {})
            rows.append([algorithm, *(metrics.get(key) for key, _ in METRICS),
                         method.get("error", "")])
            chart.append((algorithm, metrics.get("hit_pct")))
        fill_table(self.result_table, ["Алгоритм", *(label for _, label in METRICS), "Ошибка"],
                   rows)
        self.accuracy.rows = chart
        self.accuracy.setMinimumHeight(max(70, 24 * len(chart)))
        self.accuracy.update()
        self.comparison_save.setEnabled(bool(rows))
        if hasattr(self, "plot_method"):
            self.plot_method.blockSignals(True)
            self.plot_method.clear()
            for index, (label, _) in enumerate(chart):
                self.plot_method.addItem(label, index)
            self.plot_method.blockSignals(False)
            self.select_plot_method()

    def save_comparison(self):
        if self.comparison is not None:
            self.save_experiment(self.comparison)

    def build_diagnostics(self):
        widget, layout = page("Диагностика")
        layout.addWidget(QLabel("Живой курсор · текущая траектория"))
        self.live_plot = GazePlot()
        layout.addWidget(self.live_plot, 1)
        layout.addWidget(QLabel("Офлайн · попадания по клавишам и траектория фиксации"))
        selectors = QHBoxLayout()
        self.plot_method = QComboBox()
        self.plot_method.setAccessibleName("Алгоритм")
        self.plot_method.currentIndexChanged.connect(self.select_plot_method)
        self.plot_fixation = QComboBox()
        self.plot_fixation.setAccessibleName("Фиксация")
        self.plot_fixation.currentIndexChanged.connect(self.render_fixation)
        selectors.addWidget(self.plot_method)
        selectors.addWidget(self.plot_fixation, 1)
        layout.addLayout(selectors)
        self.fixation_summary = QLabel("Нет данных")
        layout.addWidget(self.fixation_summary)
        self.recorded_plot = GazePlot()
        layout.addWidget(self.recorded_plot, 1)
        return widget

    def update_live_diagnostics(self, target, predictions):
        if hasattr(self, "live_plot"):
            self.live_plot.set_data(target, predictions)

    def select_plot_method(self, *_):
        self.plot_fixation.blockSignals(True)
        self.plot_fixation.clear()
        group = self.selected_plot_group()
        for index, fixation in enumerate(group.get("fixations", [])):
            label = fixation.get("key") or "Точка"
            self.plot_fixation.addItem(f"{label} · {fixation['id']}", index)
        self.plot_fixation.blockSignals(False)
        self.render_fixation()

    def selected_plot_group(self):
        index = self.plot_method.currentData()
        return self.comparison["results"][index] if index is not None else {}

    def render_fixation(self, *_):
        index = self.plot_fixation.currentData()
        if index is None:
            self.fixation_summary.setText("Нет данных")
            self.recorded_plot.set_data()
            return
        fixations = self.selected_plot_group()["fixations"]
        fixation = fixations[index]
        width, height = self.comparison["screen"]
        keys = {
            key: (x / width, y / height, w / width, h / height)
            for key, (x, y, w, h) in self.comparison.get("geometry", {}).items()
        }
        hits = {}
        for item in fixations:
            if item.get("key") is not None and item.get("hit_pct") is not None:
                hits.setdefault(item["key"], []).append(item["hit_pct"])
        heat = {key: sum(values) / len(values) / 100 for key, values in hits.items()}
        target = fixation["target"]
        self.recorded_plot.set_data(
            (target[0] / width, target[1] / height),
            ((x / width, y / height) for x, y in fixation["trajectory"]), keys, heat,
        )
        self.fixation_summary.setText(f"Средняя ошибка фиксации · {fixation['mean_px']:.1f} px")

    def build_history(self):
        widget, layout = page("История")
        self.history_list = QListWidget()
        self.history_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.history_list.itemSelectionChanged.connect(self.render_history)
        layout.addWidget(self.history_list, 1)
        self.history_table = QTableWidget()
        self.history_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        layout.addWidget(self.history_table, 2)
        actions = QHBoxLayout()
        add_button(actions, "Обновить", self.refresh_history)
        add_button(actions, "Открыть в сравнении", self.open_historical_comparison)
        add_button(actions, "Экспорт JSON / CSV", self.export_history)
        layout.addLayout(actions)
        self.refresh_history()
        return widget

    def save_experiment(self, experiment):
        saved = dict(experiment)
        saved.setdefault("version", 1)
        saved.setdefault("experiment_id", uuid4().hex)
        saved.setdefault("saved_at", datetime.now().astimezone().isoformat(timespec="seconds"))
        path = DATA_DIR / "experiments" / f"{saved['experiment_id']}.json"
        try:
            write_json(path, saved)
        except (OSError, ValueError, TypeError) as error:
            QMessageBox.warning(self, "Ошибка сохранения", str(error))
            return None
        if hasattr(self, "history_list"):
            self.refresh_history()
        return path

    def refresh_history(self):
        self.history_list.clear()
        experiments = []
        for path in (DATA_DIR / "experiments").glob("*.json"):
            try:
                entry = json.loads(path.read_text(encoding="utf-8-sig"))
                experiments.append((entry["saved_at"], entry))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        for stamp, entry in sorted(experiments, key=lambda pair: pair[0], reverse=True):
            kind = KINDS.get(entry.get("kind"), "Сравнение")
            self.history_list.addItem(f"{stamp} · {kind} · {entry.get('dataset_id') or 'Без датасета'}")
            self.history_list.item(self.history_list.count() - 1).setData(
                Qt.ItemDataRole.UserRole, entry)
        self.render_history()

    def selected_history(self):
        return [item.data(Qt.ItemDataRole.UserRole) for item in self.history_list.selectedItems()]

    @staticmethod
    def history_rows(entries):
        from .algorithms import ALGORITHMS

        for entry in entries:
            for method in entry.get("results", [entry]):
                algorithm = method.get("algorithm", method.get("settings", {}).get("algorithm"))
                prefix = [entry.get("saved_at"), entry.get("dataset_id"),
                          ALGORITHMS.get(algorithm, algorithm)]
                for name, value in method.get("metrics", {}).items():
                    yield [*prefix, dict(METRICS).get(name, name), value]
                if method.get("error"):
                    yield [*prefix, "Ошибка", method["error"]]

    def render_history(self):
        fill_table(self.history_table, ["Время", "Датасет", "Алгоритм", "Метрика", "Значение"],
                   list(self.history_rows(self.selected_history())))

    def open_historical_comparison(self):
        entries = self.selected_history()
        if len(entries) != 1 or "results" not in entries[0]:
            QMessageBox.information(self, "История", "Выбери одно сохранённое сравнение.")
            return
        self.show_comparison(entries[0])
        QMessageBox.information(self, "История", "Сравнение загружено. Открой «Сравнение» или «Диагностика».")

    def export_history(self):
        entries = self.selected_history()
        if not entries:
            QMessageBox.information(self, "Экспорт", "Выбери один или несколько экспериментов.")
            return
        name, file_type = QFileDialog.getSaveFileName(
            self, "Экспорт экспериментов", "experiment.json", "JSON (*.json);;CSV (*.csv)")
        if not name:
            return
        path = Path(name)
        try:
            if "CSV" in file_type:
                if path.suffix.lower() != ".csv":
                    path = path.with_suffix(".csv")
                with path.open("w", encoding="utf-8-sig", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["Время", "Датасет", "Алгоритм", "Метрика", "Значение"])
                    writer.writerows(self.history_rows(entries))
            else:
                write_json(path, entries[0] if len(entries) == 1 else entries)
        except (OSError, ValueError, TypeError) as error:
            QMessageBox.warning(self, "Ошибка экспорта", str(error))
