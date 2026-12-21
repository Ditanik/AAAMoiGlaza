import time
from pathlib import Path
from uuid import uuid4

import numpy as np
from PyQt6.QtCore import QPoint, Qt, QTimer
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QListWidget, QMainWindow, QMessageBox, QPushButton,
    QSizePolicy, QSpinBox, QStackedWidget, QVBoxLayout, QWidget,
)

from app import CalibWidget, CursorOverlay
from app_config import load_config
from gaze import EMASmoother
from keyboard_widget import KeyboardWidget

from .algorithms import ALGORITHMS, Model
from .benchmark import control_metrics
from .camera import Camera
from .offline import DATA_DIR, OfflineMixin, add_button, page, write_json


def spin(low, high, value, decimals=0):
    field = QDoubleSpinBox() if decimals else QSpinBox()
    if decimals:
        field.setDecimals(decimals)
        field.setSingleStep(10 ** -decimals)
    field.setRange(low, high)
    field.setValue(value)
    return field


class LabWindow(OfflineMixin, QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Gaze Lab")
        self.resize(1100, 680)
        self.cfg = load_config(Path(__file__).resolve().parents[1] / "config.json")
        self.camera = None
        self.dataset = None
        self.model = None
        self.mode = None
        self.workset = None
        self.last_frame = 0.0
        self.fps = 0.0
        self.trajectory = []
        self.smoother = EMASmoother()
        self.pages = QStackedWidget()
        self.nav = QListWidget()
        self.nav.setFixedWidth(185)
        root = QWidget()
        layout = QHBoxLayout(root)
        layout.setContentsMargins(18, 18, 18, 18)
        layout.setSpacing(18)
        layout.addWidget(self.nav)
        layout.addWidget(self.pages, 1)
        self.setCentralWidget(root)
        for title, builder in (
            ("Живой тест", self.build_live), ("Алгоритмы", self.build_settings),
            ("Калибровка", self.build_calibration), ("Сравнение", self.build_comparison),
            ("Диагностика", self.build_diagnostics), ("История", self.build_history)
        ):
            self.nav.addItem(title)
            self.pages.addWidget(builder())
        self.nav.currentRowChanged.connect(self.pages.setCurrentIndex)
        self.nav.setCurrentRow(0)
        self.build_surface()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(30)
        self.set_status("Камера выключена")

    def build_live(self):
        widget, layout = page("Живой тест")
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        form = QFormLayout()
        self.camera_index = spin(0, 20, self.cfg.camera)
        self.camera_button = QPushButton("Включить камеру")
        self.camera_button.clicked.connect(self.toggle_camera)
        self.phrase = QLineEdit("я печатаю глазами")
        form.addRow("Камера", self.camera_index)
        form.addRow("", self.camera_button)
        form.addRow("Фраза для контрольного ввода", self.phrase)
        layout.addLayout(form)
        add_button(layout, "Свободный ввод · на весь экран", lambda: self.start_typing(False))
        add_button(layout, "Контрольный ввод · на весь экран", lambda: self.start_typing(True))
        layout.addStretch()
        return widget

    def build_settings(self):
        widget, layout = page("Алгоритмы")
        form = QFormLayout()
        self.algorithm = QComboBox()
        for name, title in ALGORITHMS.items():
            self.algorithm.addItem(title, name)
        self.power = spin(0.1, 8.0, 1.5, 2)
        self.epsilon = spin(0.000001, 1.0, 0.0004, 6)
        self.head = QCheckBox()
        self.head.setChecked(True)
        self.ema = QCheckBox()
        self.ema.setChecked(True)
        self.alpha = spin(0.01, 1.0, self.cfg.alpha, 2)
        self.dwell = spin(250, 3000, self.cfg.dwell_ms)
        self.drift = QCheckBox()
        for label, field in (
            ("Метод", self.algorithm), ("Степень настраиваемого IDW", self.power),
            ("Epsilon IDW", self.epsilon), ("Учитывать положение головы", self.head),
            ("Компенсация дрейфа по проверочным фиксациям", self.drift),
            ("Сглаживание EMA", self.ema), ("Коэффициент EMA", self.alpha),
            ("Удержание взгляда, мс", self.dwell),
        ):
            form.addRow(label, field)
        layout.addLayout(form)
        for field in (self.algorithm, self.power, self.epsilon, self.head, self.drift):
            signal = getattr(field, "currentIndexChanged", None) or getattr(field, "valueChanged", None) or field.toggled
            signal.connect(self.fit)
        layout.addStretch()
        return widget

    def build_calibration(self):
        widget, layout = page("Калибровка")
        form = QFormLayout()
        self.grid = QComboBox()
        self.grid.addItems(["3×3", "4×3", "5×4", "5×5", "6×5", "Своя сетка"])
        self.grid.setCurrentIndex(2)
        self.cols, self.rows = spin(3, 8, 5), spin(3, 8, 4)
        self.validation = QCheckBox("Собрать проверочные фиксации отдельным проходом")
        self.validation.setChecked(True)
        form.addRow("Сетка", self.grid)
        form.addRow("Своя сетка · столбцы", self.cols)
        form.addRow("Своя сетка · строки", self.rows)
        form.addRow(self.validation)
        layout.addLayout(form)
        add_button(layout, "Начать калибровку", self.start_calibration)
        add_button(layout, "Записать независимый тест по всем клавишам", self.start_key_test)
        add_button(layout, "Открыть датасет или старую калибровку", self.import_dataset)
        self.cal_status = QLabel("Датасет не открыт")
        self.cal_status.setWordWrap(True)
        layout.addWidget(self.cal_status)
        layout.addStretch()
        return widget

    def build_surface(self):
        self.surface = QWidget()
        layout = QVBoxLayout(self.surface)
        layout.setContentsMargins(12, 12, 12, 12)
        top = QHBoxLayout()
        self.run_status = QLabel()
        self.run_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        top.addWidget(self.run_status, 1)
        self.run_algorithm = QComboBox()
        for name, title in ALGORITHMS.items():
            self.run_algorithm.addItem(title, name)
        self.run_algorithm.currentIndexChanged.connect(self.switch_live_algorithm)
        top.addWidget(self.run_algorithm)
        add_button(top, "Завершить · Esc", self.end_run)
        layout.addLayout(top)
        # Reserve the text line in all modes so the keyboard keeps its geometry.
        self.typed = QLabel()
        self.typed.setTextFormat(Qt.TextFormat.PlainText)
        self.typed.setFixedHeight(67)
        self.typed.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        layout.addWidget(self.typed)
        self.surface_pages = QStackedWidget()
        layout.addWidget(self.surface_pages, 1)
        self.keyboard = KeyboardWidget()
        for key in self.keyboard.keys:
            key.setMinimumSize(44, 48)
            if key.key_id == "learn":
                key.set_label("Завершить")
        self.cal_canvas = CalibWidget()
        self.surface_pages.addWidget(self.keyboard)
        self.surface_pages.addWidget(self.cal_canvas)
        self.overlay = CursorOverlay(self.surface)
        self.overlay.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.overlay.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.escape = QShortcut(QKeySequence("Esc"), self.surface)
        self.escape.activated.connect(self.end_run)
        # A separate top-level surface keeps the navigation out of measurements.
        self.surface.closeEvent = self.close_surface

    def close_surface(self, event):
        event.ignore()
        self.end_run()

    def set_status(self, message):
        self.status.setText(message)

    def toggle_camera(self):
        if self.camera is not None:
            self.camera.requestInterruption()
            self.camera_button.setEnabled(False)
            return
        self.cfg.camera = self.camera_index.value()
        self.camera = Camera(self.cfg, self)
        self.camera.frame.connect(self.on_frame)
        self.camera.failed.connect(self.camera_failed)
        self.camera.finished.connect(self.camera_finished)
        self.camera.start()
        self.camera_button.setText("Выключить камеру")
        self.camera_index.setEnabled(False)
        self.set_status("Открываю камеру…")

    def camera_failed(self, message):
        self.set_status(message)
        self.end_run()
        self.set_status(message)

    def camera_finished(self):
        self.camera.deleteLater()
        self.camera = None
        self.fps = self.last_frame = 0.0
        self.camera_button.setText("Включить камеру")
        self.camera_button.setEnabled(True)
        self.camera_index.setEnabled(True)

    def tracking_ready(self):
        if self.camera and time.monotonic() - self.last_frame < 0.6:
            return True
        QMessageBox.information(self, "Камера", "Включи камеру и дождись появления потока кадров.")
        return False

    def benchmark_params(self):
        return dict(power=self.power.value(), epsilon=self.epsilon.value(),
                    use_head=self.head.isChecked(), drift=self.drift.isChecked(),
                    alpha=self.alpha.value() if self.ema.isChecked() else 1.0)

    def accept_dataset(self, dataset):
        super().accept_dataset(dataset)
        self.fit()

    def fit(self, *_):
        self.model = None
        if not self.dataset:
            return
        params = self.benchmark_params()
        params.pop("alpha")
        try:
            self.model = Model(self.algorithm.currentData(), self.dataset["screen"], **params)
            self.model.fit(self.dataset["fixations"])
        except (ValueError, KeyError) as exc:
            self.model = None
            self.cal_status.setText(str(exc))
        else:
            self.cal_status.setText(f"Датасет {self.dataset['id']} · {self.algorithm.currentText()}")
        self.smoother.reset()

    def show_surface(self, mode):
        self.surface_pages.setCurrentWidget(self.cal_canvas if mode == "grid" else self.keyboard)
        self.run_algorithm.setVisible(mode == "type")
        self.run_algorithm.blockSignals(True)
        self.run_algorithm.setCurrentIndex(self.algorithm.currentIndex())
        self.run_algorithm.blockSignals(False)
        self.surface.setGeometry(self.screen().geometry())
        self.surface.showFullScreen()
        QApplication.processEvents()
        self.mode = mode
        self.overlay.setGeometry(self.surface.rect())
        self.overlay.raise_()
        self.overlay.setVisible(mode == "type")

    def switch_live_algorithm(self, index):
        if self.mode == "type":
            self.save_typing()
            self.algorithm.setCurrentIndex(index)
            if self.model is None:
                self.mode = None
                self.surface.hide()
                QMessageBox.warning(self, "Алгоритм", self.cal_status.text())
                return
            self.reset_typing()

    def settings(self):
        return dict(self.benchmark_params(), algorithm=self.algorithm.currentData(),
                    dwell_ms=self.dwell.value(), camera=self.cfg.camera, mirror=self.cfg.mirror)

    def start_typing(self, controlled):
        if not self.tracking_ready():
            return
        if self.model is None:
            QMessageBox.information(self, "Калибровка", "Сначала собери или открой калибровку.")
            return
        self.target_text = self.phrase.text().strip() if controlled else None
        if controlled and not self.target_text:
            QMessageBox.information(self, "Контрольный ввод", "Введи контрольную фразу.")
            return
        self.show_surface("type")
        self.reset_typing()

    def reset_typing(self):
        self.text = ""
        self.started = time.monotonic()
        self.events = []
        self.corrections = 0
        self.paused = False
        self.cooldown = 0
        self.keyboard.set_upper(False)
        self.keyboard.set_paused(False)
        self.smoother.reset()
        self.trajectory = []
        self.reset_dwell()
        self.render_text()

    def render_text(self):
        prompt = f"Цель  {self.target_text}" if self.target_text is not None else "Свободный ввод"
        self.typed.setText(prompt + "\n" + self.text.replace("\n", " ↵ ")[-140:])

    def reset_dwell(self):
        self.dwell_key = None
        self.dwell_start = 0.0
        self.keyboard.set_progress(None, 0.0)

    def type_at(self, now, features):
        if features is None or self.model is None:
            self.reset_dwell()
            self.smoother.reset()
            self.overlay.set_cursor(None)
            return
        x, y = self.model.predict(features)
        w, h = self.dataset["screen"]
        self.smoother.alpha = self.benchmark_params()["alpha"]
        px, py = self.smoother.update(x / w * self.surface.width(), y / h * self.surface.height())
        self.overlay.set_cursor((px, py))
        self.trajectory.append([px / self.surface.width(), py / self.surface.height()])
        self.trajectory = self.trajectory[-240:]
        key = self.keyboard.key_at(self.surface.mapToGlobal(QPoint(int(px), int(py))))
        if now < self.cooldown or key is None or (self.paused and key != "pause"):
            self.reset_dwell()
        elif key != self.dwell_key:
            self.reset_dwell()
            self.dwell_key, self.dwell_start = key, now
        else:
            frac = (now - self.dwell_start) * 1000 / self.dwell.value()
            self.keyboard.set_progress(key, frac)
            if frac >= 1:
                self.reset_dwell()
                self.keyboard.flash(key)
                self.cooldown = now + 0.35
                self.activate_key(key, now)

    def activate_key(self, key, now):
        self.events.append(dict(key=key, t=now-self.started, dwell_ms=self.dwell.value()))
        if key.startswith("ch:"):
            self.text += key[3:].upper() if self.keyboard.upper else key[3:]
        elif key == "enter":
            self.text += "\n"
        elif key == "back" and self.text:
            self.text = self.text[:-1]
            self.corrections += 1
        elif key == "clear" and self.text:
            self.text = ""
            self.corrections += 1
        elif key == "reg":
            self.keyboard.set_upper(not self.keyboard.upper)
        elif key == "copy":
            QApplication.clipboard().setText(self.text)
        elif key == "pause":
            self.paused = not self.paused
            self.keyboard.set_paused(self.paused)
        elif key in ("dwell-", "dwell+"):
            self.dwell.setValue(self.dwell.value() + (100 if key == "dwell+" else -100))
        elif key == "learn":
            self.end_run()
        elif key == "recalib":
            self.end_run()
            self.start_calibration()
            return
        self.render_text()
        if self.mode == "type" and self.target_text == self.text:
            self.end_run()

    def save_typing(self):
        elapsed = time.monotonic() - self.started
        metrics = control_metrics(self.target_text or "", self.text, elapsed, self.corrections)
        if self.target_text is None:
            metrics.update(errors=None, cer=None)
        self.update_live_diagnostics(None, self.trajectory)
        self.save_experiment(dict(version=1, kind="live", dataset_id=self.dataset["id"],
                                  settings=self.settings(), metrics=metrics, target=self.target_text,
                                  text=self.text, events=self.events, completed=self.target_text == self.text,
                                  trajectory=self.trajectory))


    def start_calibration(self):
        if not self.tracking_ready():
            return
        cols, rows = (self.cols.value(), self.rows.value()) if self.grid.currentIndex() == 5 else (
            int(part) for part in self.grid.currentText().split("×")
        )
        self.show_surface("grid")
        width, height = self.surface.width(), self.surface.height()
        self.workset = dict(version=1, id=uuid4().hex, kind="real", screen=[width, height],
                            geometry={}, fixations=[], settings=self.settings())
        grid = [(float(x * width), float(y * height)) for y in np.linspace(.20, .92, rows)
                for x in np.linspace(.10, .90, cols)]
        targets = [("fit", point, None) for point in grid]
        if self.validation.isChecked():
            targets.extend(("val", point, None) for point in grid)
        self.start_capture(targets)

    def start_key_test(self):
        if not self.tracking_ready():
            return
        if not self.dataset:
            QMessageBox.information(self, "Тест", "Сначала собери или открой калибровку.")
            return
        if self.dataset["kind"] == "synthetic":
            QMessageBox.information(self, "Тест", "Для реального теста открой реальную калибровку.")
            return
        self.show_surface("keys")
        width, height = self.surface.width(), self.surface.height()
        source_w, source_h = self.dataset["screen"]
        if [width, height] != [source_w, source_h] and self.dataset.get("complete") is not None:
            self.mode = None
            self.surface.hide()
            QMessageBox.information(self, "Размер экрана", "Повтори калибровку на этом экране.")
            return
        geometry = {}
        targets = []
        for button in self.keyboard.keys:
            origin = button.mapTo(self.surface, QPoint())
            x, y = origin.x(), origin.y()
            w, h = button.width(), button.height()
            geometry[button.key_id] = [x, y, w, h]
            targets.append(("test", (x + w / 2, y + h / 2), button.key_id))
        # A new geometry never changes the meaning of older test samples.
        fit = []
        for fix in self.dataset["fixations"]:
            if fix["role"] != "test":
                x, y = fix["target"]
                fit.append(dict(fix, target=[x * width / source_w, y * height / source_h]))
        self.workset = dict(self.dataset, id=uuid4().hex, screen=[width, height],
                            geometry=geometry, fixations=fit, settings=self.settings())
        self.start_capture(targets)

    def start_capture(self, targets):
        self.capture_id = uuid4().hex
        self.targets = targets
        self.capture_index = 0
        self.typed.setText("Смотри на центр выделенной цели и удерживай взгляд.")
        self.begin_fixation()

    def begin_fixation(self):
        role, target, key = self.targets[self.capture_index]
        self.fixation = dict(id=uuid4().hex, session_id=self.capture_id, role=role,
                             target=list(target), key=key, samples=[])
        self.fixation_started = time.monotonic()
        progress = f"{self.capture_index + 1} / {len(self.targets)}"
        if key is None:
            pos = self.cal_canvas.mapFrom(self.surface, QPoint(*map(round, target)))
            self.cal_canvas.set_text("")
            self.cal_canvas.set_target((pos.x(), pos.y()))
        else:
            self.keyboard.set_progress(key, 1)
        stage = {"fit": "Обучение", "val": "Проверка", "test": "Независимый тест"}[role]
        self.typed.setText(f"{stage} · {progress}\nСмотри в центр выделенной цели.")

    def capture_frame(self, now, features, state):
        age = now - self.fixation_started
        if age < .8:
            return
        samples = self.fixation["samples"]
        samples.append(dict(t=now, features=features, tracking=features is not None, state=state))
        if age < 2:
            return
        if sum(row["tracking"] for row in samples) < 5:
            self.begin_fixation()
            self.typed.setText(self.typed.text() + " Повтор · нужно больше кадров с открытыми глазами.")
            return
        self.workset["fixations"].append(self.fixation)
        self.capture_index += 1
        if self.capture_index < len(self.targets):
            self.begin_fixation()
        else:
            self.end_run()

    def end_run(self):
        mode, self.mode = self.mode, None
        if mode is None:
            return
        self.surface.hide()
        self.keyboard.set_progress(None, 0)
        if mode == "type":
            self.save_typing()
        elif self.workset:
            dataset, self.workset = self.workset, None
            dataset["complete"] = self.capture_index == len(self.targets)
            if sum(f["role"] == "fit" for f in dataset["fixations"]) >= 6:
                try:
                    write_json(DATA_DIR / "datasets" / (dataset["id"] + ".json"), dataset)
                except OSError as exc:
                    QMessageBox.warning(self, "Сохранение датасета", str(exc))
                self.accept_dataset(dataset)

    def on_frame(self, now, features, state):
        delta = now - self.last_frame
        self.last_frame = now
        if 0 < delta < .6:
            rate = 1 / delta
            self.fps = rate if not self.fps else .9 * self.fps + .1 * rate
        status = f"{state}  ·  {self.fps:.0f} FPS  ·  {self.algorithm.currentText()}  ·  удержание {self.dwell.value()} мс"
        self.run_status.setText(status)
        self.set_status(status)
        if self.mode == "type" and hasattr(self, "started"):
            if delta > .3:
                self.reset_dwell()
                self.smoother.reset()
            self.type_at(now, features)
        elif self.mode in ("grid", "keys") and self.workset is not None:
            self.capture_frame(now, features, state)

    def tick(self):
        if self.mode == "type":
            self.keyboard.tick(30)
            if time.monotonic() - self.last_frame > .5:
                self.type_at(time.monotonic(), None)
                self.run_status.setText("Нет свежих кадров")

    def closeEvent(self, event):
        self.end_run()
        if self.camera is not None:
            self.camera.requestInterruption()
            if not self.camera.wait(2000):
                event.ignore()
                self.camera.finished.connect(self.close)
                return
        super().closeEvent(event)
