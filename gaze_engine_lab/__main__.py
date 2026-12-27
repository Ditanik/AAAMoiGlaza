import json
import sys
from hashlib import sha256
from queue import Empty
from time import monotonic

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QWidget,
    QLabel,
    QPushButton,
    QComboBox,
    QCheckBox,
    QSpinBox,
    QDoubleSpinBox,
    QVBoxLayout,
    QHBoxLayout,
    QTabWidget,
    QFormLayout,
    QMessageBox,
)

from .camera import HOME
from .runtime import BASE, OV, GF, Worker
from .stage import Stage, SCENARIOS, MODES, LIVE, CAL
from .calibration import train, fit_paths
from .history import History


def combo(items):
    widget = QComboBox()
    widget.addItems(items)
    return widget


def button(text, action):
    b = QPushButton(text)
    b.clicked.connect(action)
    return b


def preview(label, image, width, height):
    if not image.size:
        label.clear()
        return
    ratio = min(width / image.shape[1], height / image.shape[0])
    img = cv2.resize(image, None, fx=ratio, fy=ratio)
    q = QImage(img.data, img.shape[1], img.shape[0], img.strides[0], QImage.Format.Format_BGR888)
    label.setPixmap(QPixmap.fromImage(q))


class Lab(QWidget):
    def __init__(self):
        super().__init__()
        self.worker = self.stage = self.latest = None
        self.profile = None
        self.setWindowTitle("AAAMoiGlaza  /  Лаборатория взгляда")
        self.resize(1060, 690)
        main = QVBoxLayout(self)
        top = QHBoxLayout()
        self.camera = QSpinBox()
        self.camera.setRange(0, 20)
        self.camera.setPrefix("Камера № ")
        self.descriptions = {
            BASE: "Радужки и геометрия лица • Face Landmarker • штатная «Поза + стабильность» или общая калибровка.",
            OV: "gaze-estimation-adas-0002 • направление взгляда по двум глазам и позе головы • общая калибровка.",
            GF: "MGazeNet • 258 признаков • только для некоммерческих исследований (CC BY-NC-SA 4.0).",
        }
        try:
            from .community import ENGINES

            self.descriptions.update(
                {k: "Экспериментальный адаптер • см. COMMUNITY.md" for k in ENGINES}
            )
        except ImportError:
            pass
        self.engine = combo(self.descriptions.keys())
        self.device = combo(["CPU"])
        self.toggle = button("Включить камеру", self.switch)
        for item in (self.camera, self.engine, self.device, self.toggle):
            top.addWidget(item)
        main.addLayout(top)
        self.description = QLabel()
        self.description.setWordWrap(True)
        main.addWidget(self.description)
        self.status = QLabel(
            "Выберите движок и включите камеру. Обработка локальная, без записи видео."
        )
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        main.addWidget(self.status)
        self.tabs = QTabWidget()
        main.addWidget(self.tabs)
        setup = QWidget()
        self.tabs.addTab(setup, "Камера и калибровка")
        row = QHBoxLayout(setup)
        left = QVBoxLayout()
        row.addLayout(left, 1)
        self.image = QLabel("Предпросмотр")
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left.addWidget(self.image, 1)
        eyes = QHBoxLayout()
        self.eyes = [QLabel(), QLabel()]
        for label in self.eyes:
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            eyes.addWidget(label)
        left.addLayout(eyes)
        self.stats = QLabel()
        self.stats.setMinimumHeight(98)
        left.addWidget(self.stats)
        form = QFormLayout()
        row.addLayout(form, 1)
        self.protocol = combo([])
        self.mode = combo(MODES)
        self.saved = QLabel()
        self.saved.setWordWrap(True)
        form.addRow("Протокол", self.protocol)
        form.addRow("Маршрут", self.mode)
        form.addRow(button("Начать калибровку", lambda: self.begin(CAL)))
        form.addRow(self.saved)
        self.smooth = QCheckBox("Показывать также сглаженную точку")
        self.smooth.setChecked(True)
        form.addRow(self.smooth)
        form.addRow(button(LIVE, lambda: self.begin(LIVE)))
        form.addRow(QLabel("Для см и градусов заполните все три поля:"))
        self.physical = []
        for name in ("Ширина экрана", "Высота экрана", "До глаз"):
            field = QDoubleSpinBox()
            field.setRange(0, 500)
            field.setSuffix(" см")
            field.setSpecialValueText("не задано")
            self.physical.append(field)
            form.addRow(name, field)
        self.scenario = combo(SCENARIOS)
        form.addRow("Опыт", self.scenario)
        form.addRow(button("Запустить измерение", lambda: self.begin(self.scenario.currentText())))
        form.addRow(QLabel("Esc — выход из опыта. Пробел — повтор при обучении."))
        self.history = History()
        self.tabs.addTab(self.history, "Исследования и экспорт")
        self.engine.currentIndexChanged.connect(self.configure)
        for control in (self.protocol, self.mode, self.device):
            control.currentIndexChanged.connect(self.load)
        self.camera.valueChanged.connect(self.load)
        self.configure()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(16)

    def configure(self):
        name = self.engine.currentText()
        self.description.setText(self.descriptions[name])
        self.device.clear()
        self.device.addItem("CPU")
        if name == OV:
            try:
                from openvino import Core

                self.device.addItems([s for s in Core().available_devices if s.startswith("GPU")])
            except Exception:
                pass
        self.protocol.clear()
        self.protocol.addItem("Общий Ridge")
        if name == BASE:
            self.protocol.addItem("Штатный AAAMoiGlaza")
        elif name == GF:
            self.protocol.addItem("Штатный GazeFollower SVR")
        elif name == "gazetrack":
            self.protocol.addItem("Gazetrack · полином LOO")
        if name == "gazetrack":
            self.description.setText(
                "Экспериментальный ETH-XGaze ResNet-18. Нужен разрешённый локальный GAZETRACK_WEIGHTS, см. COMMUNITY.md."
            )
            try:
                import torch

                if torch.cuda.is_available():
                    self.device.addItem("CUDA")
            except ImportError:
                pass
        if name == "gazemap":
            self.description.setText(
                "Только некоммерческие исследования. Нужны веса GazeMap и исходная геометрия MPIIGaze, см. COMMUNITY.md."
            )
        self.load()

    def key(self):
        screen = self.screen()
        scale = screen.devicePixelRatio()
        size = screen.size()
        return dict(
            version=1,
            engine=self.engine.currentText(),
            device=self.device.currentText(),
            camera=self.camera.value(),
            display=screen.name(),
            screen=[round(size.width() * scale), round(size.height() * scale)],
            protocol=self.protocol.currentText(),
            route=self.mode.currentText(),
        )

    def path(self):
        digest = sha256(json.dumps(self.key(), sort_keys=True).encode()).hexdigest()
        return HOME / f"profile-{digest}.json"

    def load(self):
        self.profile = None
        try:
            path = self.path()
            if path.exists():
                data = json.loads(path.read_text(encoding="utf-8"))
                if data["key"] == self.key() and isinstance(data["model"], dict):
                    self.profile = data
        except (OSError, ValueError, TypeError, KeyError):
            self.saved.setText("Ошибка профиля. Повторите калибровку.")
            return
        self.saved.setText(
            "Профиль загружен. Проверьте на новых целях."
            if self.profile
            else "Для выбранных настроек нужна калибровка."
        )

    def switch(self):
        if self.worker:
            self.worker.done.set()
            self.toggle.setEnabled(False)
            self.status.setText("Освобождаем камеру…")
            return
        self.worker = Worker(
            self.camera.value(), self.engine.currentText(), self.device.currentText()
        )
        self.worker.start()
        self.status.setText("Загрузка модели и подключение камеры…")
        self.toggle.setText("Остановить / сменить движок")
        for w in (self.camera, self.engine, self.device):
            w.setEnabled(False)

    def poll(self):
        worker = self.worker
        if not worker:
            return
        try:
            if worker.error or not worker.is_alive():
                if self.stage:
                    self.stage.close()
                self.status.setText(worker.error or "Камера остановлена")
                if not worker.is_alive():
                    self.worker = self.latest = None
                    for w in (self.camera, self.engine, self.device, self.toggle):
                        w.setEnabled(True)
                    self.toggle.setText("Включить камеру")
                    for label in (self.stats, self.image, *self.eyes):
                        label.clear()
                return
            for _ in range(4):
                try:
                    s = worker.queue.get_nowait()
                except Empty:
                    break
                self.latest = s
                if self.stage:
                    self.stage.consume(s)
                elif not worker.done.is_set():
                    self.show_sample(s)
            if self.stage:
                self.stage.tick(monotonic())
        except Exception as e:
            if self.stage:
                self.stage.close()
            self.status.setText(f"Ошибка опыта: {e}")
            worker.done.set()
            worker.error = self.status.text()

    def show_sample(self, s):
        self.status.setText(
            "Готово • "
            + (
                s.obs.message
                if s.features is not None or not s.obs.features
                else "движок не получил признаков"
            )
        )
        preview(self.image, cv2.flip(s.frame, 1), 440, 310)
        for i, label in enumerate(self.eyes):
            if s.eyes:
                preview(label, s.eyes[i], 170, 80)
            else:
                label.clear()
        h, w = s.frame.shape[:2]
        pose = (
            "—"
            if not s.obs.features
            else " / ".join(f"{n:.1f}°" for n in np.degrees(s.obs.features[4:7]))
        )
        light = cv2.cvtColor(s.frame[::8, ::8], cv2.COLOR_BGR2GRAY).mean()
        self.stats.setText(
            f"{w} × {h}   •   камера {s.fps:.1f} FPS   •   анализ {s.obs.fps:.1f} Гц\n"
            f"Задержка {s.latency:.1f} мс   •   CPU {s.cpu:.0f}%   •   {s.ram:.0f} МиБ\n"
            f"Яркость {light:.0f}/255   •   качество {s.obs.quality:.0%}\n"
            f"Поворот / наклон / крен: {pose}"
        )

    def begin(self, task):
        if self.stage:
            return
        self.load()
        if (
            not self.worker
            or not self.latest
            or monotonic() - self.latest.t > 0.5
            or self.latest.features is None
        ):
            QMessageBox.information(
                self, "Камера", "Нужен свежий кадр с открытыми глазами. Проверьте предпросмотр."
            )
            return
        if self.protocol.currentIndex() > 0 and self.mode.currentIndex() == 3:
            QMessageBox.information(self, "Маршрут", "Для движения выберите общий Ridge.")
            return
        if task != CAL and not self.profile:
            QMessageBox.information(
                self, "Профиль", "Сначала выполните калибровку для этих настроек."
            )
            return
        self.stage = Stage(
            self, task, self.mode.currentIndex(), self.profile, self.smooth.isChecked()
        )
        self.stage.setScreen(self.screen())
        self.stage.setGeometry(self.screen().geometry())
        self.stage.showFullScreen()

    def completed(self, stage):
        if stage.settings != self.key():
            raise RuntimeError("Настройки изменились. Прогон отменён.")
        duration = monotonic() - stage.started
        if stage.task == CAL:
            if stage.motion:
                model = fit_paths(stage.groups)
            else:
                native = False
                if self.protocol.currentIndex() > 0:
                    native = {GF: "GF", BASE: True, "gazetrack": self.key()}[
                        self.engine.currentText()
                    ]
                model = train(stage.groups, stage.targets, native)
            profile = dict(key=self.key(), model=model, calibration_s=duration)
            path = self.path()
            path.parent.mkdir(exist_ok=True, parents=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(profile, allow_nan=False), encoding="utf-8")
            tmp.replace(path)
            self.load()
            self.saved.setText(
                f"Собрано: {len(stage.groups)} за {duration:.1f} с. Проверьте точность."
            )
            self.scenario.setCurrentIndex(0)
            return
        cm = stage.cm
        meta = dict(
            stage.settings,
            scenario=stage.task,
            calibration_s=stage.profile["calibration_s"],
            cm=cm if all(cm) else None,
            captured=stage.captured,
            duration_s=len(stage.targets) * (stage.duration - stage.grace),
            wall_s=duration,
            expected_trials=len(stage.targets),
            valid_trials=len({r["trial"] for r in stage.rows if r["pred"] is not None}),
        )
        if stage.keys:
            meta["selections"] = stage.selections
            meta["selection_accuracy"] = sum(
                v["selected"] == v["expected"] for v in stage.selections
            ) / len(stage.targets)
        if stage.task in SCENARIOS[6:]:
            poses = [
                [r["pose"] for r in stage.rows if r["trial"] == i and r["pose"]] for i in range(3)
            ]
            valid = False
            if min(map(len, poses)) >= 5:
                a, b, c = [np.median(p, axis=0) for p in poses]
                meta["pose_medians"] = [p.tolist() for p in (a, b, c)]
                if stage.task == SCENARIOS[6]:
                    valid = (
                        min(abs(b[0] - a[0]), abs(c[0] - a[0])) > 0.065
                        and (b[0] - a[0]) * (c[0] - a[0]) < 0
                    )
                else:
                    valid = b[-1] < 0.94 * a[-1] and c[-1] > 1.06 * a[-1]
            meta["pose_verified"] = bool(valid)
            if not valid:
                meta["scenario"] += " (изменение не подтверждено)"
            meta["omit_angle"] = True
        self.history.add(meta, stage.rows)
        self.tabs.setCurrentWidget(self.history)
        self.saved.setText(f"Целей с прогнозом: {meta['valid_trials']}/{len(stage.targets)}")

    def closeEvent(self, event):
        if self.stage:
            self.stage.close()
        if self.worker:
            self.worker.done.set()
            self.worker.join(2)
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(
        "QPushButton, QComboBox, QSpinBox, QDoubleSpinBox {padding: 5px;} "
        "QTabBar::tab {padding: 9px 18px;} QLabel {font-size: 13px;}"
    )
    lab = Lab()
    lab.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
